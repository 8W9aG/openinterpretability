"""Circuit measures on neurons and heads (harness/circuit_measures.py, #4284)."""

import pytest

from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.patching import circuit_measures as cm
from tests.conftest import VOCAB, FakeTokenizer


def _task():
    clean = [[1, 2, 3, 4], [5, 6, 7, 8], [2, 4, 6, 8]]
    corrupted = [[9, 2, 3, 4], [10, 6, 7, 8], [11, 4, 6, 8]]
    return cm.PairTask(clean, corrupted, good=[3, 7, 12], bad=[13, 14, 15])


@pytest.fixture
def runner(tiny_gpt2):
    return NeuronHookRunner(tiny_gpt2, FakeTokenizer())


def _everything(runner):
    units = [cm.Member("N", layer, i) for layer in range(runner.n_layers)
             for i in range(runner.mlp_width(layer))]  # fmt: skip
    units += [cm.Member("H", layer, i) for layer in range(runner.n_layers)
              for i in range(runner.n_heads)]  # fmt: skip
    return units


def test_members_parse_from_slugs_and_pages():
    assert cm.Member.parse("L4/N2999") == cm.Member("N", 4, 2999)
    assert cm.Member.parse("models/m/L7/H2.html") == cm.Member("H", 7, 2)
    assert str(cm.Member("H", 7, 2)) == "L7/H2"
    with pytest.raises(ValueError, match=r"^not a neuron or head: L1/F3$"):
        cm.Member.parse("L1/F3")


def test_keeping_everything_keeps_the_whole_metric(runner):
    task = _task()
    means = cm.task_means(runner, task)
    full = cm.ablated(runner, task, means)
    empty = cm.ablated(runner, task, means, keep=True)
    every = cm.measures(runner, task, means, _everything(runner))
    assert set(every) == {"faithfulness", "necessity", "full", "empty"}
    assert every["full"] == pytest.approx(full)
    assert every["empty"] == pytest.approx(empty)
    assert every["faithfulness"] == pytest.approx(1, abs=1e-4)
    assert every["necessity"] == pytest.approx(1, abs=1e-4)
    none = cm.measures(runner, task, means, [])
    assert none["faithfulness"] == pytest.approx(0, abs=1e-4)
    assert none["necessity"] == pytest.approx(0, abs=1e-4)


def test_ablating_a_head_changes_the_metric(runner):
    task = _task()
    means = cm.task_means(runner, task)
    heads = [cm.Member("H", 0, 0), cm.Member("H", 1, 1)]
    assert cm.ablated(runner, task, means, heads) != pytest.approx(cm.ablated(runner, task, means))


def test_attribution_scores_every_neuron_and_head(runner):
    scores = cm.attribution(runner, _task())
    assert len(scores) == len(_everything(runner))
    assert any(abs(v) > 0 for v in scores.values())


def test_grow_keeps_the_seed_then_adds_the_strongest():
    scores = {cm.Member("N", 0, i): float(i) for i in range(5)}
    seed = [cm.Member("H", 1, 0)]
    assert cm.grow(seed, scores, 3) == [seed[0], cm.Member("N", 0, 4), cm.Member("N", 0, 3)]


def test_random_like_keeps_layers_and_kinds(runner):
    import random

    members = [cm.Member("N", 1, 3)] * 20 + [cm.Member("H", 0, 1)] * 20
    other = cm.random_like(runner, members, random.Random(0))
    assert [(m.kind, m.layer) for m in other] == [("N", 1)] * 20 + [("H", 0)] * 20
    neurons = [m.index for m in other if m.kind == "N"]
    heads = [m.index for m in other if m.kind == "H"]
    assert all(0 <= i < runner.mlp_width(1) for i in neurons)
    assert any(i >= runner.n_heads for i in neurons)
    assert all(0 <= i < runner.n_heads for i in heads)
    assert all(m.index < VOCAB * 100 for m in other)


def test_masks_select_single_neuron_or_head_slice_and_return_none_when_empty(runner):
    import torch

    assert cm._masks(runner, [], "N", keep=False, layer=0) is None
    n_mask = cm._masks(runner, [cm.Member("N", 0, 1)], "N", keep=False, layer=0)
    assert n_mask is not None and n_mask.dtype is torch.bool
    assert n_mask.nonzero(as_tuple=True)[0].tolist() == [1]

    d = runner.head_dim(0)
    h_mask = cm._masks(runner, [cm.Member("H", 0, 0)], "H", keep=False, layer=0)
    assert h_mask is not None and h_mask.dtype is torch.bool
    assert h_mask.nonzero(as_tuple=True)[0].tolist() == list(range(d))


def test_measures_rejects_flat_span_and_accepts_exact_threshold(monkeypatch):
    def flat(_runner, _task, _means, _members=(), keep=False):
        return 1.0

    monkeypatch.setattr(cm, "ablated", flat)
    with pytest.raises(
        ValueError, match=r"^the task's metric doesn't change when every unit is ablated$"
    ):
        cm.measures(None, None, None, [])

    def edge(_runner, _task, _means, _members=(), keep=False):
        return 0.0 if keep else 1e-9

    monkeypatch.setattr(cm, "ablated", edge)
    got = cm.measures(None, None, None, [])
    assert got["faithfulness"] == pytest.approx(0.0)


def test_null_necessity_defaults_and_argument_forwarding(monkeypatch):
    seen_rand = []
    seen_meas = []

    def fake_rand(runner, members, rng):
        seen_rand.append((runner, members, rng.randrange(1000)))
        return [cm.Member("N", 0, len(seen_rand))]

    def fake_meas(runner, task, means, picked):
        seen_meas.append((runner, task, means, picked))
        return {"necessity": float(len(seen_meas))}

    monkeypatch.setattr(cm, "random_like", fake_rand)
    monkeypatch.setattr(cm, "measures", fake_meas)
    members = [cm.Member("N", 0, 0)]
    out = cm.null_necessity("r", "t", "m", members)
    assert len(out) == 64
    assert all(r == "r" and ms is members for r, ms, _ in seen_rand)
    assert all(r == "r" and t == "t" and mn == "m" for r, t, mn, _ in seen_meas)
