"""Prompt coverage against a matched baseline, by kind, and its minimal set (#4777)."""

import random
from collections import Counter
from datetime import UTC, datetime

from openinterpretability.explain import explain_coverage as ec
from openinterpretability.explain.explain_groups import HEAD


def _units():
    """Two layers, each with 4 heads and 20 neuron poles."""
    out = []
    for layer in (0, 1):
        out += [(layer, h, HEAD) for h in range(4)]
        out += [(layer, n, "positive") for n in range(20)]
    return out


def test_a_matched_draw_keeps_each_layers_heads_and_poles():
    keep = [(0, 0, HEAD), (0, 1, HEAD), (0, 3, "positive"), (1, 2, HEAD)]
    for seed in range(5):
        drawn = ec.matched_draw(random.Random(seed), _units(), keep)
        kinds = Counter((u[0], u[2] == HEAD) for u in drawn)
        assert kinds == {(0, True): 2, (0, False): 1, (1, True): 1}
        assert len(set(drawn)) == len(drawn)


def test_the_minimal_set_keeps_ninety_percent_with_fewer_units():
    weights = {"a": 0.5, "b": 0.4, "c": 0.05, "d": 0.05}  # a + b is exactly 0.9 in floats

    def share(units):
        return min(1.0, sum(weights[u] for u in units))

    keep = list(weights)
    found = ec.minimal_set(share, keep, share(keep))
    assert share(found) >= 0.9 * share(keep) and len(found) < len(keep)
    assert set(found) == {"a", "b"}  # the two small units go; dropping b would fall below


def test_a_unit_that_carries_everything_is_the_minimal_set():
    found = ec.minimal_set(lambda units: 1.0 if "key" in units else 0.0, ["x", "key", "y"], 1.0)
    assert found == ["key"]


def test_minimal_set_reuses_batched_leave_one_out_without_pass_one_calls():
    weights = {"a": 0.5, "b": 0.4, "c": 0.05, "d": 0.05}
    calls = []

    def share(units):
        calls.append(list(units))
        return min(1.0, sum(weights[u] for u in units))

    keep = ["a", "b", "c", "d"]
    loo = [0.5, 0.6, None, 0.95]  # None forces infinite drop so "c" is tried last
    found = ec.minimal_set(share, keep, 1.0, leave_one_out=loo)
    assert len(calls) == len(keep)  # Pass 2 only; zero Pass 1 calls
    assert set(found) == {"a", "b"}


def test_batched_leave_one_out_and_vectorized_keep_hooks_match_sequential(
    tiny_gpt2, tmp_path, monkeypatch
):
    import copy

    import pytest

    from openinterpretability import explain as ex
    from openinterpretability.harness.hooks import NeuronHookRunner
    from tests.conftest import FakeTokenizer

    monkeypatch.setenv(ex.MEANS_ENV, str(tmp_path / "means"))
    monkeypatch.setattr(ex, "WINDOW", 4)
    # float64: the batched and sequential passes sum in different orders. In float32 that
    # rounding differs by BLAS library, Accelerate or OpenBLAS, by up to 1.2e-4 (#8344).
    runner = NeuronHookRunner(copy.deepcopy(tiny_gpt2).double(), FakeTokenizer())
    texts = ["the cat sat on the mat", "a dog ran in the park and sat", "hello there friend"] * 3
    means = ex.unit_means(runner, "tiny", texts, 200)
    prompt, token = "the cat sat on", 5
    # Include both poles of neuron 3 in layer 0, plus a negative pole and an attention head.
    keep = [(0, 3, "positive"), (0, 3, "negative"), (1, 2, "negative"), (1, 0, HEAD)]
    clean = ec._log_prob(runner, prompt, token, -1)
    ablated = ec._log_prob(runner, prompt, token, -1, ec.keep_hooks(runner, means, []))
    expected = [
        ec._share(
            clean,
            ablated,
            ec._log_prob(
                runner, prompt, token, -1, ec.keep_hooks(runner, means, keep[:i] + keep[i + 1 :])
            ),
        )
        for i in range(len(keep))
    ]
    batched = ec._leave_one_out(runner, means, prompt, token, -1, keep)
    assert batched == pytest.approx(expected, abs=1e-9)
    # minimal=False batches keep + random draws in one pass and skips minimal_set pruning.
    order = (
        [(u, 1.0, "VERIFIED", True) for u in keep]
        + [((0, n, "positive"), 0.1, "unstudied", False) for n in range(6)]
        + [((1, h, HEAD), 0.1, "unstudied", False) for h in range(2)]
    )
    full = ec.prompt_coverage(runner, prompt, means, token, -1, order, draws=3, seed=7)
    monkeypatch.setattr(
        ec, "minimal_set", lambda *a, **k: (_ for _ in ()).throw(AssertionError("called minimal"))
    )
    fast = ec.prompt_coverage(
        runner, prompt, means, token, -1, order, draws=3, seed=7, minimal=False
    )
    for key in ("units", "clean", "ablated", "kept", "coverage", "raw", "random", "random_spread"):
        assert fast[key] == pytest.approx(full[key], abs=1e-9)
    assert fast["random_draws"] == pytest.approx(full["random_draws"], abs=1e-9)
    assert fast["overshoot"] == full["overshoot"]
    assert fast["random_matched"] is True
    assert fast["heads_kept"] == full["heads_kept"] == {1: 1}
    assert fast["n_heads"] == full["n_heads"] == runner.n_heads
    assert fast["heads_only"] is None and fast["poles_only"] is None
    assert fast["minimal_units"] == [] and fast["minimal_coverage"] is None

    # Empty keep set with minimal=False skips random draws cleanly.
    empty_order = [(u, 0.1, "unstudied", False) for u in keep]
    empty_fast = ec.prompt_coverage(runner, prompt, means, token, -1, empty_order, minimal=False)
    assert empty_fast["units"] == 0 and empty_fast["random"] is None
    assert empty_fast["random_draws"] == [] and empty_fast["heads_kept"] == {}

    # Also verify None propagation and overshoot clamping in _fast_coverage and _leave_one_out.
    from types import SimpleNamespace

    monkeypatch.setattr(
        ec,
        "scorer",
        lambda *a, **k: SimpleNamespace(
            clean=-1.0,
            ablated=-5.0,
            raw=lambda sets: [1.5, None, 1.2, 0.4][: len(sets)],
            masks=lambda sets: (
                __import__("torch").zeros(2, 1, 8, dtype=__import__("torch").bool),
                __import__("torch").zeros(2, 1, 8, dtype=__import__("torch").bool),
                __import__("torch").zeros(2, 1, 2, dtype=__import__("torch").bool),
            ),
            raw_masks=lambda m: [None, 1.5, 0.4, 0.2],
        ),
    )
    over = ec.prompt_coverage(
        runner, prompt, SimpleNamespace(heads=None), token, -1, order, draws=3, minimal=False
    )
    assert over["coverage"] == 1.0 and over["raw"] == 1.5 and over["overshoot"] is True
    assert over["kept"] == pytest.approx(1.0) and over["random_draws"] == [1.0, 0.4]
    assert over["n_heads"] is None
    assert ec._leave_one_out(runner, means, prompt, token, -1, keep) == [None, 1.0, 0.4, 0.2]

    monkeypatch.setattr(
        ec,
        "scorer",
        lambda *a, **k: SimpleNamespace(
            clean=-1.0, ablated=-1.0, raw=lambda sets: [None] * len(sets)
        ),
    )
    flat = ec.prompt_coverage(runner, prompt, means, token, -1, order, draws=2, minimal=False)
    assert flat["coverage"] is None and flat["kept"] == -1.0 and flat["overshoot"] is False
    assert flat["random"] is None and flat["random_draws"] == []


def test_the_page_cautions_and_marks_an_unmatched_baseline(tmp_path, record):
    from openinterpretability.builder.compiler import compile_site
    from openinterpretability.builder.pages.explanation_pages import load_views
    from openinterpretability.core.records.explanation_records import CoverageDetail
    from tests.test_explanation_records import _record, _write

    old = _record(datetime(2026, 11, 17, tzinfo=UTC)).model_copy(
        update={"prompt_coverage": 1.0, "random_coverage": 0.0006, "explained_share": 0.099}
    )
    assert old.coverage_caution  # a low explained share, whatever the coverage
    detail = CoverageDetail(
        heads_only=0.97, poles_only=0.02, heads_kept={0: 6, 1: 5}, n_heads=8,
        minimal_units=["L0/H2", "L1/H4"], minimal_coverage=0.93, random_spread=0.05,
    )  # fmt: skip
    new = old.model_copy(
        update={"written": datetime(2026, 11, 18, tzinfo=UTC), "random_coverage": 0.95,
                "explained_share": 0.6, "coverage_detail": detail}
    )  # fmt: skip
    assert new.coverage_caution  # coverage within 0.2 of the matched baseline
    assert not new.model_copy(update={"random_coverage": 0.3}).coverage_caution
    for r in (old, new):
        _write(tmp_path / "wiki", r)
    (prompt,) = load_views(tmp_path / "wiki", states={})
    compile_site([record], tmp_path / "site", explanations=[prompt])
    newest = (tmp_path / "site" / prompt.newest.href).read_text()
    assert "Coverage here does not show that the answer is understood." in newest
    assert "matched by kind and layer" in newest and "L0/H2, L1/H4" in newest
    assert "6 of layer 0" in newest and "8 heads" in newest
    oldest = next(v for v in prompt.explanations if v.record.coverage_detail is None)
    assert "(not matched)" in (tmp_path / "site" / oldest.href).read_text()
