"""Causal scrubbing of a neuron pole with the detection judge as the labeller (#3210)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from openinterpretability.core.analysis.explanation import (
    CausalScrub,
    ExplanationScores,
    ScoredWindow,
)
from openinterpretability.core.schemas import NeuronIdentifier
from openinterpretability.harness.patching.scrubbing import causal_scrub, downstream_kl, site
from openinterpretability.harness.scoring.explanation_scores import label_windows, measure_windows
from openinterpretability.harness.units import NeuronUnit


def _unit(pole="positive", skip_first=False, neuron=2):
    ident = NeuronIdentifier(model_name="toy", layer=1, neuron_idx=neuron, pole=pole)
    return NeuronUnit(ident, skip_first)


def _window(activations, judged=None):
    return ScoredWindow(
        text="t", tokens=["t"] * len(activations), activations=activations, label=False,
        judged=judged,
    )  # fmt: skip


def test_the_site_is_the_peak_of_the_measured_tokens():
    assert site(_window([0.1, 0.9, 0.3]), skip_first=False) == 1
    assert site(_window([5.0, 0.2, 0.4]), skip_first=True) == 2
    assert site(_window([5.0]), skip_first=True) is None


def test_downstream_kl_averages_from_the_site_on():
    unpatched = torch.zeros(3, 4)
    patched = unpatched.clone()
    patched[0, 0] = 9.0  # before the site: not counted
    assert downstream_kl(patched, unpatched, 1) == 0.0
    patched[2, 0] = 2.0
    p = torch.log_softmax(unpatched[2], -1)
    q = torch.log_softmax(patched[2], -1)
    expected = float((p.exp() * (p - q)).sum()) / 2
    assert downstream_kl(patched, unpatched, 1) == pytest.approx(expected)


def _measured(runner, unit, texts, judged):
    windows = measure_windows(runner, texts, unit)
    return label_windows(windows, 1e9, [], fuzzing=False, judged=judged)


def _scrub_texts(toy_runner, unit):
    """Two copies of one text judged active, and another text judged inactive.

    For the toy neuron, the two texts have different peaks on both poles.
    """
    windows = _measured(toy_runner, unit, ["abcdef", "abcdef", "zzzzzz"], [True, True, False])
    assert max(windows[0].activations) > 0
    assert max(windows[0].activations) != pytest.approx(max(windows[2].activations))
    return windows


@pytest.mark.parametrize("pole", ["positive", "negative"])
def test_a_same_label_source_with_the_same_value_changes_nothing(toy_runner, pole):
    unit = _unit(pole)
    windows = _scrub_texts(toy_runner, unit)
    scrub = causal_scrub(toy_runner, unit, windows, seed=0)
    assert scrub is not None and scrub.labeller == "detection"
    # The lone inactive window has no same-label source, so only the two active ones count.
    assert (scrub.targets, scrub.judged_active, scrub.judged_inactive) == (2, 2, 1)
    assert scrub.same_kl == pytest.approx(0.0, abs=1e-6)
    assert scrub.simulated_kl == pytest.approx(0.0, abs=1e-6)
    assert scrub.different_kl > 1e-6


def test_a_judged_inactive_target_gets_a_same_label_source(toy_runner):
    unit = _unit()
    windows = _scrub_texts(toy_runner, unit)
    windows = [*windows, windows[2]]  # a second inactive window, identical to the first
    scrub = causal_scrub(toy_runner, unit, windows, seed=1)
    assert (scrub.targets, scrub.judged_inactive) == (4, 2)
    assert scrub.same_kl == pytest.approx(0.0, abs=1e-6)


def test_scrubbing_needs_a_neuron_pole_and_both_labels(toy_runner):
    unit = _unit()
    one_label = _measured(toy_runner, unit, ["abcdef", "qrstuv"], [True, True])
    assert causal_scrub(toy_runner, unit, one_label, seed=0) is None
    unjudged = _measured(toy_runner, unit, ["abcdef", "qrstuv"], [None, None])
    assert causal_scrub(toy_runner, unit, unjudged, seed=0) is None
    two = _measured(toy_runner, unit, ["abcdef", "qrstuv"], [True, False])
    assert causal_scrub(toy_runner, unit, two, seed=0) is None  # no same-label source
    head = SimpleNamespace(skip_first=False)
    assert causal_scrub(toy_runner, head, two + two, seed=0) is None


def test_the_score_summary_reports_the_scrubbing():
    from openinterpretability.cli_score import _summary

    scores = ExplanationScores(
        slug="toy/L1/N2-positive", explanation="x", threshold=1.0, window_tokens=8,
        quantiles=1, quantile_edges=[], seed=0, corpus="c", candidate_windows=0,
        active_windows=0,
    )  # fmt: skip
    assert "Causal scrubbing" not in _summary(scores)
    scrub = CausalScrub(labeller="detection", targets=3, judged_active=2, judged_inactive=1,
                        same_kl=0.01, different_kl=0.5, simulated_kl=0.02)  # fmt: skip
    line = _summary(scores.model_copy(update={"scrubbing": scrub})).splitlines()[-1]
    assert line == (
        "Causal scrubbing KL (3 windows): same label 0.0100 · simulated 0.0200 · other label 0.5000"
    )


def test_round_kl_keeps_six_significant_digits():
    from openinterpretability.harness.patching.scrubbing import _round_kl

    assert _round_kl(0.0) == 0.0
    assert _round_kl(1.2345678e-8) == 1.23457e-08
    assert _round_kl(0.12345678) == 0.123457


def test_token_level_simulated_values_replace_the_label_mean(toy_runner):
    unit = _unit()
    windows = _scrub_texts(toy_runner, unit)
    # Exact real activations at every token give zero simulated KL; zero predictions give > 0.
    exact = [list(w.activations) for w in windows]
    scrub_exact = causal_scrub(toy_runner, unit, windows, seed=0, simulated=exact)
    assert scrub_exact is not None and scrub_exact.labeller == "token_simulation"
    assert scrub_exact.simulated_kl == pytest.approx(0.0, abs=1e-6)
    assert scrub_exact.different_kl > 1e-6

    # Negative predictions clamp to 0.0 (same effect as 0.0).
    zeros = [[0.0] * len(w.tokens) for w in windows]
    negatives = [[-5.0] * len(w.tokens) for w in windows]
    scrub_zero = causal_scrub(toy_runner, unit, windows, seed=0, simulated=zeros)
    scrub_neg = causal_scrub(toy_runner, unit, windows, seed=0, simulated=negatives)
    assert scrub_zero is not None and scrub_neg is not None
    assert scrub_zero.simulated_kl > 1e-6
    assert scrub_zero.simulated_kl == scrub_neg.simulated_kl
    # Same seed gives identical same_kl and different_kl across labellers.
    base = causal_scrub(toy_runner, unit, windows, seed=0)
    assert base is not None
    assert (scrub_zero.same_kl, scrub_zero.different_kl) == (base.same_kl, base.different_kl)


def test_token_level_simulated_values_validate_lengths(toy_runner):
    unit = _unit()
    windows = _scrub_texts(toy_runner, unit)
    with pytest.raises(ValueError, match="expected 3"):
        causal_scrub(toy_runner, unit, windows, seed=0, simulated=[[0.0]])
    short = [[] for _ in windows]
    with pytest.raises(ValueError, match="exceeds simulated length"):
        causal_scrub(toy_runner, unit, windows, seed=0, simulated=short)
