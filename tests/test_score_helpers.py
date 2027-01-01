"""`score` passes each part of its draw on, and labels fuzzing windows by their marks (#3595)."""

from types import SimpleNamespace

import pytest

import openinterpretability.cli  # noqa: F401  (cli_evidence imports it first)
import openinterpretability.cli_score_helpers as helpers
from openinterpretability.core.analysis.explanation import ExplanationScores, ScoredWindow
from openinterpretability.harness.scoring.explanation_scores import (
    Window,
    remeasure,
    sample_heldout,
)
from openinterpretability.harness.scoring.rule_baseline import _best_cut

ES = "openinterpretability.harness.scoring.explanation_scores"


def _peaks(monkeypatch, peak):
    """Make each text one two-token window whose first token has ``peak(text)``."""

    def measure(runner, texts, unit):
        return [Window(t, ["x", "y"], [peak(t), 0.0]) for t in texts]

    monkeypatch.setattr(f"{ES}.cut_windows", lambda r, t, n: t)
    monkeypatch.setattr(f"{ES}.measure_windows", measure)


def test_draw_task_passes_each_part_of_the_draw_on(monkeypatch, capsys):
    calls = []
    sample = SimpleNamespace(
        quantile_edges=[0.5], candidate_windows=9, active_windows=1, detection=[], fuzzing=[],
        inactive_sampling="uniform",
    )  # fmt: skip
    monkeypatch.setattr(
        "openinterpretability.cli_evidence.read_corpus", lambda c: ([], "c", "s", 0)
    )
    monkeypatch.setattr(helpers, "_threshold", lambda s: 1.0)
    monkeypatch.setattr(helpers, "_with_first_token_floor", lambda r, s: s)
    monkeypatch.setattr(helpers, "_sample", lambda *a: calls.append(a) or sample)
    monkeypatch.setattr("openinterpretability.agents.judge.ScoringTask", lambda **kw: kw)
    sub = SimpleNamespace(
        identifier=None, head_profile="H", dictionary_profile="D", superposition_profile="S",
        first_token_floor=False, natural_language_explanation="e",
    )  # fmt: skip
    task = helpers._draw_task("runner", sub, "corpus", 3, 8, 2, 4, 50)
    assert calls[0][-4:] == (50, 2, 4, False)  # the cap, and a uniform draw by default
    assert (task["head_profile"], task["dictionary_profile"]) == ("H", "D")
    assert "Measuring held-out 8-token windows (seed 3)" in capsys.readouterr().err


def test_score_task_keeps_the_corpus_hash(monkeypatch):
    monkeypatch.setattr(helpers, "_measure", lambda scores, runner, unit: scores)
    monkeypatch.setattr("openinterpretability.harness.units.submission_unit", lambda t: None)
    task = SimpleNamespace(
        identifier=SimpleNamespace(slug="u"), explanation="e", threshold=1.0, window_tokens=8,
        quantiles=2, quantile_edges=[0.5], seed=0, corpus="c", corpus_sha256="abc",
        candidate_windows=0, active_windows=0, detection=[], fuzzing=[],
        fuzzing_decoys="matched-shape", inactive_sampling="uniform",
    )  # fmt: skip
    answers = SimpleNamespace(active=[], correct=[], probabilities=None)
    scores = helpers._score_task(task, None, answers, answers, "judge", "")
    assert (scores.corpus_sha256, scores.inactive_sampling) == ("abc", "uniform")


def test_score_task_embeds_and_reads_both_answers(monkeypatch, capsys):
    """The encoder name reaches the scores, and a bad fuzzing answer names fuzzing (#14262)."""
    monkeypatch.setattr(helpers, "_measure", lambda scores, runner, unit: scores)
    monkeypatch.setattr("openinterpretability.harness.units.submission_unit", lambda t: None)
    encoders = []
    monkeypatch.setattr(f"{ES}.embedding_similarities", lambda m, e, t: encoders.append(m) or [])
    task = SimpleNamespace(
        identifier=SimpleNamespace(slug="u"), explanation="e", threshold=1.0, window_tokens=8,
        quantiles=2, quantile_edges=[0.5], seed=0, corpus="c", corpus_sha256="abc",
        candidate_windows=0, active_windows=0, detection=[], fuzzing=[],
        fuzzing_decoys="matched-shape", inactive_sampling="uniform",
    )  # fmt: skip
    answers = SimpleNamespace(active=[], correct=[], probabilities=None)
    scores = helpers._score_task(task, None, answers, answers, "judge", "enc")
    assert scores.embedding_model == "enc" and encoders == ["enc"]
    assert "Embedding the explanation and windows with enc…" in capsys.readouterr().err
    bad = SimpleNamespace(active=[], correct=[1], probabilities=None)
    with pytest.raises(Exception, match="^fuzzing answer names texts"):
        helpers._read_answers(task, answers, bad)


def test_unmeasured_refuses_answers_of_another_length():
    window = SimpleNamespace(text="a", tokens=["a"], highlighted=(), weight=None)
    with pytest.raises(ValueError):
        helpers._unmeasured([window], [True], [None], [])


def test_summary_line_gives_each_split(monkeypatch):
    def split(ba, tpr, fpr, weighted=None, auroc=None):
        return SimpleNamespace(
            balanced_accuracy=ba, true_positive_rate=tpr, false_positive_rate=fpr,
            weighted_specificity=weighted, auroc=auroc,
        )  # fmt: skip

    scores = SimpleNamespace(
        detection=split(0.6, 0.5, 0.3), fuzzing=split(0.7, 0.8, 0.4, 0.65, 0.75),
        embedding_auroc=None, active_windows=1, candidate_windows=2, rule_baseline=None,
        scrubbing=None, controls=[],
    )  # fmt: skip
    assert helpers._summary(scores) == (
        "Detection 0.60 (TPR 0.50, FPR 0.30) · fuzzing 0.70 (TPR 0.80, FPR 0.40, "
        "weighted specificity 0.65, AUROC 0.75) · embedding AUROC — · "
        "1/2 held-out windows active"
    )
    scores.detection = None
    assert helpers._summary(scores).startswith("Detection — · fuzzing 0.70")


def test_summary_lists_the_rules_and_the_controls_gap(monkeypatch):
    monkeypatch.setattr("openinterpretability.score_controls.gap_summary", lambda s: "GAP")
    scores = SimpleNamespace(
        detection=None, fuzzing=None, embedding_auroc=None, active_windows=1,
        candidate_windows=2, rule_baseline={"b": 0.25, "a": 0.5}, scrubbing=None, controls=[1],
    )  # fmt: skip
    lines = helpers._summary(scores).split("\n")
    assert lines[1:] == ["Explanation-free rules (upper bounds): a 0.50, b 0.25", "GAP"]


def test_the_first_fuzzing_window_has_its_true_marks(toy_runner, monkeypatch):
    _peaks(monkeypatch, lambda t: int(t) / 10)
    texts = [str(i) for i in range(10)]
    sample = sample_heldout(toy_runner, texts, None, 0.75, seed=0, quantiles=1, per_quantile=1)
    assert [w.highlighted for w in sample.fuzzing] == [(0,)]  # one window: n = 0, true marks


def test_remeasure_labels_fuzzing_windows_by_their_marks(monkeypatch):
    _peaks(monkeypatch, lambda t: 1.0)
    window = ScoredWindow(text="t", tokens=["x", "y"], activations=[], highlighted=[1],
                          label=True, judged=True)  # fmt: skip
    scores = ExplanationScores(
        slug="u", explanation="e", threshold=0.5, window_tokens=2, quantiles=1,
        quantile_edges=[], seed=0, corpus="c", candidate_windows=1, active_windows=1,
        fuzzing_windows=[window],
    )  # fmt: skip
    (fuzzed,) = remeasure(scores, None, None).fuzzing_windows
    assert not fuzzed.label  # active, but its mark is on the cold token


def test_best_cut_refuses_labels_of_another_length():
    with pytest.raises(ValueError):
        _best_cut([1.0, 2.0], [True])
