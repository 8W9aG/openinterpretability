"""Which differences ``reproduce`` reports as a mismatch, and which as a warning (#13764).

These tests give ``_coverage`` and ``_figures`` hand-made values, with no model. Each test
checks the label of each message, so that a reader of the CI log can find the number.
"""

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from openinterpretability.core.records.explanation_records import (
    CoverageDetail,
    ExplanationFigures,
    ExplanationRecord,
)
from openinterpretability.reproduce import Tolerance
from openinterpretability.reproduce_explanation import ExplanationReport, _coverage, _figures

COVERAGE = {  # explain_coverage.prompt_coverage's result, as the record holds it
    "coverage": 0.8, "raw": 0.8, "random": 0.1, "random_matched": True,
    "random_spread": 0.02, "heads_only": 0.3, "poles_only": 0.4, "heads_kept": {},
    "minimal_units": [(0, 1, "positive")], "minimal_coverage": 0.7,
}  # fmt: skip


def _record() -> ExplanationRecord:
    return ExplanationRecord(
        model_name="m", prompt="Hi", position=0, answer="!", explained_share=0.5,
        blocked_share=0.0, prompt_coverage=0.8, raw_coverage=0.8, random_coverage=0.1,
        coverage_detail=CoverageDetail.of(COVERAGE), units=[], package_version="0.1",
        written=datetime(2026, 1, 1, tzinfo=UTC),
    )  # fmt: skip


def _labels(messages: list[str]) -> list[str]:
    return [m.split(":")[0] for m in messages]


@pytest.mark.parametrize(("again", "mismatches", "warnings"), [
    ({}, [], []),
    ({"raw": 1.2}, ["raw coverage", "coverage overshoots"], []),
    ({"coverage": 0.15}, ["prompt coverage", "coverage caution"], []),
    ({"random": 0.5}, ["random coverage"], []),
    ({"heads_only": 0.9}, ["coverage heads_only"], []),
    ({"random_spread": 0.3}, [], ["coverage random_spread"]),  # #13764
    ({"minimal_coverage": 0.1}, ["minimal set's coverage"], []),
    ({"minimal_units": [(0, 2, "positive")], "minimal_coverage": 0.1}, [],
     ["minimal set", "minimal set's coverage"]),
])  # fmt: skip
def test_coverage_mismatches_and_warnings(again, mismatches, warnings):
    report = ExplanationReport(None, _record(), Tolerance())
    _coverage(report, _record(), {**COVERAGE, **again})
    assert (_labels(report.mismatches), _labels(report.warnings)) == (mismatches, warnings)


WANT = ExplanationFigures(
    tokens=["a", "b"], logit=2.0, units=[], net=1.0,
    edges=[{"source": "L0/N1+", "target": "L1/N2+", "weight": 0.5},
           {"source": "L0/N3+", "target": "L1/N2+", "weight": 0.0}],  # not in the new graph
    random_draws=[0.1, 0.2],
    reading={"L0/N1+": [0.01, 0.01], "L0/N4+": [0.0], "L1/N2+": [1.0, 2.0]},
    ablation=[{"token": "x", "before": 0.5, "after": 0.2}],
    answer_logprob=-0.1, answer_logprob_ablated=-4.0,
)  # fmt: skip
GOT = WANT.model_copy(update={"edges": WANT.edges[:1]})


def _figures_again(monkeypatch, got: ExplanationFigures) -> tuple[ExplanationReport, list]:
    """Run ``_figures`` with ``figure_data`` giving ``got``; also return its ``blocked``."""
    seen = []

    def figure_data(runner, means, result, coverage, blocked, groups):
        seen.append(blocked.blocked_units)
        return got

    monkeypatch.setattr("openinterpretability.explain_figure_data.figure_data", figure_data)
    record = SimpleNamespace(figures=WANT, inputs=SimpleNamespace(blocked=["L0/N1+"]), units=[])
    report = ExplanationReport(None, record, Tolerance())
    _figures(report, record, None, None, None, None, None)
    return report, seen


def test_figures_that_agree_pass_and_get_the_blocked_units(monkeypatch):
    report, seen = _figures_again(monkeypatch, GOT)
    assert (report.mismatches, report.warnings) == ([], [])
    assert seen == [[{"target": "L0/N1+"}]]


@pytest.mark.parametrize(("again", "mismatches", "warnings"), [
    ({"tokens": ["a", "c"]}, ["prompt tokens"], []),
    ({"logit": 3.0}, ["answer logit"], []),
    ({"net": 2.0}, ["net attribution"], []),
    ({"ablation": [{"token": "y", "before": 0.1, "after": 0.1}, *WANT.ablation]},
     ["top token of the ablation table"], []),
    ({"ablation": [{"token": "y", "before": 0.5, "after": 0.2}]},  # "x" is gone
     ["top token of the ablation table", "'x' before ablation", "'x' after ablation"], []),
    ({"random_draws": [0.1, 0.5]}, [], ["random draw 1"]),  # one draw on another CPU, #13764
    ({"random_draws": [0.1]}, ["random draws"], []),
    # Its scale is its peak, 0.01: the allowed move is 1.1e-4, and this one is 5e-4.
    ({"reading": {**GOT.reading, "L0/N1+": [0.01, 0.0105]}}, ["L0/N1+ reading at token 1"], []),
    # A log-probability's scale is at least 1: the allowed moves are 2e-3 and 4.4e-2.
    ({"answer_logprob": -0.1015, "answer_logprob_ablated": -4.0425}, [], []),
    ({"answer_logprob": -0.103}, ["answer logprob"], []),
    ({"answer_logprob_ablated": -4.05}, ["answer logprob ablated"], []),
    ({"answer_logprob": None}, ["answer logprob"], []),
    # A reading of zeros has scale 1: the allowed move is 1e-3, and this one is 1.5e-3.
    ({"reading": {**GOT.reading, "L0/N4+": [0.0015]}}, ["L0/N4+ reading at token 0"], []),
])  # fmt: skip
def test_figure_mismatches_and_warnings(monkeypatch, again, mismatches, warnings):
    report, _ = _figures_again(monkeypatch, GOT.model_copy(update=again))
    assert (_labels(report.mismatches), _labels(report.warnings)) == (mismatches, warnings)


def test_a_reading_of_another_length_fails_with_both_lengths(monkeypatch):
    got = GOT.model_copy(update={"reading": {**GOT.reading, "L1/N2+": [1.0]}})
    report, _ = _figures_again(monkeypatch, got)
    assert report.mismatches == ["L1/N2+ reading: recorded 2, reproduced 1"]


def test_a_record_without_the_answers_log_probability_skips_it(monkeypatch):
    """Records before #15497 hold neither number, though the new measurement has both."""
    old = WANT.model_copy(update={"answer_logprob": None, "answer_logprob_ablated": None})
    monkeypatch.setitem(globals(), "WANT", old)
    report, _ = _figures_again(monkeypatch, GOT)
    assert (report.mismatches, report.warnings) == ([], [])
