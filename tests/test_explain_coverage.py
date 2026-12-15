"""Coverage gains of planned experiments (openinterpretability/explain_coverage.py)."""

from types import SimpleNamespace

from openinterpretability import explain_coverage as ec
from openinterpretability import explain_plan as ep


def test_no_gain_is_measured_when_ablating_every_unit_leaves_the_answer_as_it_was(monkeypatch):
    # The model's log-probability is the same with and without the ablation.
    asked = []
    monkeypatch.setattr(ec, "keep_hooks", lambda runner, unit_means, units: list(units))
    monkeypatch.setattr(
        ec, "_log_prob", lambda r, p, t, pos, hooks=None: asked.append(hooks) or -1.0
    )
    experiments = [ep.PlannedExperiment(target=name, entity="pole", share=0.1, status="unstudied",
                                        draw="explore", rationale="", commands=[], units=[name])
                   for name in ("a", "b")]  # fmt: skip
    planned = SimpleNamespace(experiments=experiments, groups=[])
    ec.add_gains(None, "p", None, 0, -1, [("k", 0.5, "unstudied", True)], planned)
    assert [e.target for e in planned.experiments] == ["a", "b"]
    assert [e.gain for e in planned.experiments] == [None, None]
    assert asked == [None, [], ["k"]]  # clean, all ablated, the explained unit kept: no more


def test_minimal_set_scales_floor_by_full_and_orders_by_single_unit_drop():
    assert ec.minimal_set(lambda u: sum(u), [0.05, 0.45], full=0.5, keep_share=0.9) == [0.45]

    values = {
        frozenset({"a", "b"}): 0.95,
        frozenset({"b", "c"}): 0.90,
        frozenset({"a", "c"}): 0.50,
        frozenset({"a"}): 0.92,
        frozenset({"b"}): 0.50,
        frozenset({"c"}): 0.10,
    }
    assert ec.minimal_set(lambda u: values[frozenset(u)], ["a", "b", "c"], full=1.0) == ["a"]


def test_prompt_coverage_reports_random_sets_progress_label(monkeypatch):
    labels = []

    class SpyProgress:
        def __init__(self, label, total):
            labels.append(label)

        def step(self):
            pass

    monkeypatch.setattr(ec, "Progress", SpyProgress)
    monkeypatch.setattr(ec, "keep_hooks", lambda runner, means, keep: list(keep))
    monkeypatch.setattr(ec, "_log_prob", lambda r, p, t, pos, hooks=None: 0.0)
    ec.prompt_coverage(None, "p", None, 0, -1, [((0, 0, "positive"), 1.0, "VERIFIED", True)],
                       draws=1)  # fmt: skip
    assert "random sets measured" in labels

    loo_calls = []

    def fake_log_prob(r, p, t, pos, hooks=None):
        if hooks is None or hooks:
            return -1.0
        return -3.0

    monkeypatch.setattr(ec, "_log_prob", fake_log_prob)
    monkeypatch.setattr(ec, "_leave_one_out", lambda *a: loo_calls.append(a) or [0.0])
    ec.prompt_coverage(
        object(), "p", object(), 0, -1, [((0, 0, "positive"), 1.0, "VERIFIED", True)], draws=0
    )
    assert len(loo_calls) == 1
